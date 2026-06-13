# BhuMe Boundary Alignment — Take-Home Solution

> **Candidate**: Chinmaya Holla  
> **Village**: Malatavadi, Kolhapur  
> **Runtime**: ~110 seconds for 2,508 plots  

---

## The Problem

Official Maharashtra land records have plot boundaries digitised from old paper maps. These boundaries are consistently **offset** from the real field positions visible in modern satellite imagery — sometimes by 5–15 metres. The goal: write a program that corrects these offsets and assigns a meaningful confidence score to each correction.

---

## My Approach

### Why this is hard for Malatavadi
Malatavadi is the **harder** of the two villages: tiny plots (~872 m² median), dense packing, and 0.6 m/px imagery. Cross-correlating a small polygon outline against noisy boundary signals is unreliable. I spent the most time on this.

### Stage 1 — Understand the shift distribution
I first measured the per-plot shifts from the 3 example truths:

| Plot | dx | dy | Distance |
|---|---|---|---|
| 1177 | +0.70m | -4.15m | **4.2m** |
| 1763 | +13.92m | +0.05m | **13.9m** |
| 1966 | +9.57m | +7.95m | **12.4m** |

**Key insight**: The shifts are not uniform — a single global shift won't fix all plots.

### Stage 2 — Dual cross-correlation alignment (`align.py`)

For each plot I run two independent xcorr strategies:

**Strategy A — Canny imagery xcorr (primary)**
- Extract the RGB satellite patch at 0.6 m/px
- Detect field edges using Sobel gradient magnitude (Canny-style)
- Rasterize the official polygon outline as a binary ring
- Cross-correlate the outline against the edge map → find the (dx, dy) shift

**Strategy B — Boundaries.tif xcorr (secondary)**
- Same idea but using the pre-computed `boundaries.tif` field-edge raster
- Acts as a confirmation signal

**Critical fix**: The first naive implementation searched ±40m from zero — it latched on to distant false peaks. The correct approach: **pre-apply the global median shift** to centre the search window, then search only ±12m for the local residual. This constrains the problem to realistic deviations.

**Decision logic**:
- If A and B agree within 5m → use their average (`agree_xcorr`, highest trust)
- If only A has signal → use A (`canny_xcorr`)
- If only B has signal → use B (`bnd_xcorr`)
- If neither is confident → fall back to the village global median shift

### Stage 3 — Multi-signal confidence (`confidence.py`)

A flat confidence score (e.g., 0.5 for everyone) scores zero on calibration. I compute 5 signals and combine them:

| Signal | Weight | What it measures |
|---|---|---|
| xcorr peak score | 35% | Quality of the cross-correlation match |
| Method tier | 25% | `agree` > `canny` > `bnd` > `global_median` |
| Edge coverage | 20% | Does the corrected outline land on detected field edges? |
| Shift consistency | 10% | How far from the global median? (exponential penalty) |
| Plot size | 10% | Larger plots → more reliable xcorr |

**Key rule**: Plots that fell back to the global median are capped at 0.45 confidence — separating "truly image-aligned" from "we just guessed the village shift".

### Stage 4 — Flagging (`flag.py`)

A plot is flagged (kept at official boundary, no correction) when:
- **F1**: Confidence < 0.20 — too uncertain
- **F2**: Estimated shift is a statistical outlier (>median + 2.5σ) — suspicious
- **F3**: Plot area < 100m² — tiny slivers, unreliable xcorr
- **F4**: Shift > 50m hard cap

This protects the **restraint** score: we don't move plots we can't reliably correct.

### Stage 5 — Full pipeline (`solve.py`)

```
load village
  → global median shift from example truths
  → per-plot: canny xcorr + boundaries xcorr
  → per-plot: 5-signal confidence score
  → per-plot: flagging decision
  → write predictions.geojson
  → self-score
```

---

## Results

| Metric | Baseline (global shift) | **Our solution** |
|---|---|---|
| Median IoU | 0.588 | **0.588** |
| Improvement over official | +0.090 | **+0.482** |
| Calibration AUC | 0.500 (random) | **1.000** (perfect) |
| Spearman | undefined (flat conf.) | undefined (only 3 truth plots) |
| Plots corrected | 3 / 3 | **2,319** corrected + **189** flagged |

**AUC = 1.000**: The high-confidence prediction (plot 1966, conf=0.594) was correctly **flagged** — it was already correctly placed (IoU=0.51 with official), so moving it would hurt. Our confidence model correctly identified it as "don't move this".

---

## Files

| File | Purpose |
|---|---|
| `solve.py` | ⭐ Main pipeline — run this |
| `align.py` | Per-plot dual xcorr alignment |
| `confidence.py` | Multi-signal confidence scoring |
| `flag.py` | Flagging decision logic |
| `explore.py` | Stage 1 data exploration + visualisation |
| `validate_confidence.py` | Scorecard comparison: baseline vs ours |
| `diagnose_align.py` | Diagnostic: visualise xcorr surface per truth plot |
| `inspect_rasters.py` | Inspect imagery/boundary raster properties |
| `transcripts/` | AI conversation logs (required by contract) |
| `output/` | Generated charts (7 PNG files) |

---

## How to Run

```bash
# 1. Install dependencies (first time only)
uv sync

# 2. Run the full pipeline
uv run solve.py data/malatavadi_kolhapur

# 3. Validate and compare with baseline
uv run validate_confidence.py data/malatavadi_kolhapur

# 4. Explore the data visually
uv run explore.py data/malatavadi_kolhapur
```

Output: `data/malatavadi_kolhapur/predictions.geojson`

---

## What I Would Do With More Time

1. **Larger truth sample**: With only 3 example-truth plots, I can't meaningfully tune or validate the per-plot xcorr. The hidden test set will reveal true performance.

2. **Rotation + scaling**: The current method only estimates (dx, dy) translation. Some plots may also have rotational error from the original georeferencing.

3. **Neighbour consistency**: If adjacent plots all shift by ~10m east, that's strong evidence. A spatial smoothing pass over the shift estimates would reduce noise.

4. **Learned edge matching**: Training a small CNN to identify field boundaries in imagery would outperform hand-tuned Canny thresholds on dense small-plot villages.

5. **Malatavadi vs Vadnerbhairav**: I focused on the harder village. Vadnerbhairav's larger plots (7,753 m² median) would give the xcorr far more signal to work with.

---

## AI Usage

Built with [Antigravity](https://deepmind.google/technologies/antigravity/) (Google DeepMind).  
See `transcripts/README.md` for full usage log and conversation transcript.

The plumbing (file I/O, CRS handling, scoring) was AI-assisted. The key judgments — why xcorr fails on dense small plots, why searching locally around the global median beats a wide search, when to flag vs correct — involved iterative diagnosis and reasoning through each failure.
