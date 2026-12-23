---
study: sky_plotting
topic: survey
status: done
question: How do I plot Rubin pointings on the sky, with the alt/az grid for Cerro Pachon at a given time and the outlines of other surveys?
answer: Two reference notebooks, astropy for RA/Dec and alt/az at Cerro Pachon and skyproj for survey outlines; both run on w_2026_47.
uses: {}
started: 2026-12-22
---

# `sky_plotting`

## Question

How do I plot Rubin pointings on the sky, with the alt/az grid for Cerro Pachon at a given time and the outlines of other surveys?

## Current answer

A reference set, not a measurement.

| notebook | what it does | figure |
|---|---|---|
| `skycoord_radec_altaz.ipynb` | converts between RA/Dec and alt/az for Cerro Pachón at a given MJD with astropy, and plots a pointing on a Mollweide RA/Dec map with the alt/az grid | `radec-altaz_map.png` |
| `tutorial_surveys.ipynb` | the `skyproj` survey-class tutorial: preset projections and the outlines of DES, BLISS, MagLiteS and other surveys | |

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Commissioning/WCS/` (notebooks from March and April 2025).
`skycoord_radec_altaz` now saves its figure to `../figures/`. Both notebooks ran end to end on
w_2026_47.
