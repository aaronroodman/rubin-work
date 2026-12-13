---
study: streak_oscillation
topic: guider
status: active
question: Do the readout streaks of bright guide stars show image motion from 5 to 250 Hz, and is any of it common to all guiders?
answer: ''
uses: {}
started: 2026-12-13
---

# `streak_oscillation`: guide-star readout streaks as a fast image-motion probe

> **Plan:** [`streak_oscillation_plan.md`](streak_oscillation_plan.md)

## Question

Do the readout streaks of bright guide stars show image motion from 5 to 250 Hz, and is any of it common to all guiders?

## Current answer

None yet.

## Log

### 2026-12-13 — started

Study created. Plan reviewed with Aaron: 200 × 200 px / 50 ms guider configuration only; every readout cycle shifts 2000 rows, so each streak pixel crossed the star's row once, at a time set by the sequencer. Stamp period 222.02 ms from a linear fit of `STMPTIME` (0.3–0.9 ms rms scatter about it).
