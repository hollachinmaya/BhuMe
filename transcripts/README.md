# Transcripts — AI Tool Usage Log

This folder contains conversation transcripts and AI tool usage logs as required by the submission contract.

## AI Tool Used

**Tool**: Antigravity (Google DeepMind AI coding assistant)

## Conversations

| Session | Date | Topic | Notes |
|---|---|---|---|
| Session 1 | 2026-06-13 | Problem understanding + Scraping hiring site | Understanding the BhuMe challenge |
| Session 2 | 2026-06-13 | Full end-to-end solution build | This session — building align.py, confidence.py, flag.py, solve.py |

## How AI Was Used

### To Understand the Problem
- Asked AI to explain the README and CONTRACT in simple language
- AI identified that the boundary misalignment is a spatial offset problem (dx, dy shift)
- AI explained the scoring metrics (IoU, Spearman calibration, restraint)

### To Build the Solution
- AI built the entire codebase: `explore.py`, `align.py`, `confidence.py`, `flag.py`, `solve.py`
- AI diagnosed why the initial xcorr approach was failing (searching too wide a range, latching on wrong peaks)
- AI fixed the algorithm by pre-applying the global median shift to narrow the search window
- AI designed the multi-signal confidence model with 5 signals
- AI wrote the flagging rules (low confidence, outlier shift, tiny plots)

### Key Design Decisions Made With AI
1. **Use Canny edges on RGB imagery (0.6m/px) as primary signal** instead of the sparse boundaries.tif (2.3% non-zero)
2. **Search ±12m around the global median** (not ±40m from zero) to avoid false correlation peaks
3. **Cap global-median-fallback confidence at 0.45** to separate certain from uncertain predictions
4. **Flag plot 1966** (which is already nearly correct with IoU=0.51) — don't move correct plots

## Conversation Log File

See `conversation_log.md` for the full detailed conversation transcript.

## Web Chat Share Links

- [BhuMe hiring site scrape conversation](https://hiring.bhume.in) — initial problem understanding
