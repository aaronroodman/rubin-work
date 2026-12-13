# Proposal: guider streak products

Status: proposal for Aaron's review, 2026-12-13. Nothing built.

Two products: `guider_streaks`, the expensive pass over every 200 × 200 px guider file,
which keeps raw streak cutouts, derived per-row series and spectra; and a long table in
`value_added`, one row per (visit, guider), for correlation with ellipticity, wind,
elevation and the rest of `visit_telemetry`.

## 1. `guider_streaks` — incremental, partitioned by night

Layout as `guider_moments`: `products/guider_streaks/v1/nights/<YYYYMMDD>/`. The variant is
the schema version; the timing constants (`GuiderTiming`) and selection cuts go in each
night's manifest. A change to the timing model or the cutout format is a new variant.

| file | rows | holds |
|---|---|---|
| `census_<night>.parquet` | every `guider_raw` file, every configuration | ROI keys, configuration, stamp clock (TAI of stamp 0, fitted period, `STMPTIME` rms), open stamps, star row/col, peak/flux/flat-top above bias, amplifier plateau, saturated flag, `n_corrupt_closed`, parallel and serial focal-plane axes and signs, slow rows above/below, selected flag and reject reason |
| `traces/<exposure>_<det>.fits` | one per selected star | HDU 1: raw cutout, stamps × 200 rows × 61 columns (star ± 30), raw ADU, tile-compressed; stamps 0–1 included so the bias can be redone. HDU 2: per-stamp table (`STMPTIME`, fitted readout start TAI, open flag). HDU 3: per-row table (crossing time from `STMPTIME`, dwell, region fast/slow/flush/star, above/below). Header: census row and timing constants |
| `series_<night>.parquet` | one per (star, stamp, slow row) | TAI (MJD), dwell, flux (ADU), x-centroid, x-width (RMS, arcsec), pseudo-centroid control, side-band level |
| `spectra_<night>.parquet` | one per (star, quantity, segment length, frequency) | Welch ASD after per-row fixed-pattern removal, for x-centroid, x-width, fractional flux, and the two controls. Fixed segment lengths so all stars share a frequency grid: 64 rows (46.5 ms, 21.5 Hz bins), and 128 rows (93 ms, 10.7 Hz) where the segment allows |

The census is the only full pass over the raw data; it also gives the configuration
epochs, the R40 corruption history and the saturation plateaus.

**Selection** (proposed):

1. 200 × 200 px ROI, `ROIMILLI` 50 ms;
2. `n_corrupt_closed` < 100 (no flipped bits, no bright defect in the ROI);
3. peak ≥ 3000 ADU above bias in the median stamp — about 800 ADU per slow row, x-centroid
   noise about 8 mas per row;
4. unsaturated: flat top ≤ 2 px and peak < 0.85 × the amplifier's plateau;
5. star column 10–189 px;
6. ≥ 30 slow rows after dropping 10 at each end;
7. isolated: no other source above 10% of the star's peak within ± 30 columns.

Yield on the survey: 12% of stars brighter than 10,000 ADU have ≥ 30 slow rows, so
roughly 8000 traces over Jun–Dec 2026; cutouts about 1.5 MB each compressed, ~12 GB.

**Build**: one Slurm job per night; ~8000 guider files per night at 0.15 s each ≈ 20 min;
about 150 nights. Submission only with Aaron's OK.

## 2. `value_added`: table `guider_streak` — long, keyed `(visit_id, detector)`

Built from the `guider_streaks` spectra. One row per selected star:

- identifiers: `visit_id`, `day_obs`, `seq_num`, `detector`, `det_name`, `amp`;
- geometry: serial axis and sign in DVCS, star focal-plane position [mm], side, slow rows,
  open stamps;
- star: flux rate [ADU/s], peak [ADU], serial-direction FWHM from the streak width [arcsec];
- x-centroid: band RMS above the white floor [mas] in 10–20, 20–40, 40–60, 60–100,
  100–250 Hz; white floor [mas/√Hz]; peak frequency [Hz] and amplitude [mas/√Hz] in
  20–100 Hz; ellipticity equivalent RMS² / (2 σ_PSF²) [dimensionless];
- fractional flux and x-width: the same bands;
- controls: pseudo-centroid band RMS; flags.

And `guider_streak_pairs`, keyed `(visit_id, det_a, det_b)`, for guider pairs whose slow
windows overlap ≥ 30 rows: band coherence and phase, number of segments.

Both join `visit_telemetry` on `visit_id` (`sonic` wind, elevation, `psf_shape`,
`louvers`, `m1m3_support`). `visit_telemetry` now ends at 20260714; covering the
November–December nights is a separate `value_added` build.

## 3. What the study then asks

- Band RMS and the 40–60 Hz peak against wind speed, elevation, louvers, M1M3 state and
  visit ellipticity.
- Per-frequency rigid-body decomposition (translation, rotation; Esteves design matrix)
  of the coherent part, from visits with several overlapping pairs.
- MTVMS accelerometer spectra at the same times.
- The 400–600 Hz coherence.

## Questions for Aaron

1. Raw cutouts (± 30 columns, ~12 GB) or derived series only?
2. Selection thresholds: peak ≥ 3000 ADU, ≥ 30 slow rows?
3. Start date: the census finds the first 200 × 200 night; June 2026 is already mixed
   with 400 × 400.
4. `guider_streak` as new `value_added` tables, or a standalone product read through the
   catalog?
