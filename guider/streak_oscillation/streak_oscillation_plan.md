# Guider streak oscillation plan

Status: active, 2026-12-13. Study `guider/streak_oscillation` created; steps 0–2 done.

Goal: use the readout streaks of bright guide stars to look for image motion from 5 Hz to
250 Hz, from mechanical oscillation of M2, the Camera or L1–L2, as a source of the large
PSF ellipticity.

## Decisions (Aaron, 2026-12-13)

- Only the 200 × 200 px ROI with 50 ms integration (`ROIMILLI`, set by the TCS through
  `initguider`).
- All 4 guider REBs use the same sequencer file. The 8 guiders run in sync.
- Bias: a new, streak-aware bias subtraction is needed; the 10th-percentile column bias
  removes the streak. Using the streak model to optimize the guider bias in general is a
  later task.
- Readout sequence, in the amplifier frame (sense node lower left, parallel shifts move
  charge down, serial shifts left): `ROIROW` fast parallel shifts; then per ROI row,
  `ROICOL` fast serial shifts, `ROICOLS` pixel reads, `NCOL − ROICOL − ROICOLS` fast
  serial shifts; then `2000 − ROIROW − ROIROWS` fast parallel shifts. Every cycle shifts
  2000 rows, so all guiders take the same time and stay in sync. The next integration
  starts as soon as the cycle ends. The fast row shifts clear their charge. `STMPTIME`
  resolution is 1 ms.
- Names: study `guider/streak_oscillation`, library `rubinwork/guider_readout.py`, product
  `guider_streaks`. The product waits until Aaron has looked at example streaks.
- Visits: several bright, unsaturated guide stars, ideally 2 in each of the two
  focal-plane parallel-shift directions (redundant X and Y); visit PSF ellipticity
  > 0.1 (dimensionless), seeing < 1 arcsec, and a common whisker direction.

## Findings

**Sequencer file.** `guider_raw` headers carry no `SEQFILE`. The corner wavefront sensor
raw from the same exposure (R00_SW0, 20261210 seq 361) has
`SEQFILE = FP_ITL_3s_cp_v2_10.seq`. Clone: `/sdf/group/rubin/u/roodman/LSST/packages/sequencer-files`
at `e94698c`.

**Header.** The ROI keywords are `ROICOL`, `ROIROW`, `ROICOLS`, `ROIROWS`, `ROISEG`,
`ROIUNDRC`, `ROIOVERC`, `ROIOVERR` (all 0: no prescan or overscan pixels in the stamp),
`ROIFLUSH` (2 = `FlushRegister` repeats), `ROISPLIT`, `ROICCDTY`, `ROIMILLI`, `GDSSTART`.
No `PreRowsG` or `PostRowsG`. Each stamp has `STMPTIME` (TAI, rounded to 1 ms).

**Timing from the stamps** (20261127, 4 exposures × 8 guiders):

- First `STMPTIME` = `GDSSTART` + `ROIMILLI` to within 1 ms. So `STMPTIME` marks the end
  of integration, the start of `ReadGFrame`.
- Stamp spacing 222 ms (median; range 221–225 ms) for the 200 × 200 / 50 ms
  configuration, identical in all 8 guiders and for `ROIROW` from 72 to 1798 rows. So the
  readout takes 172 ms whatever the ROI row.
- 400 × 400 / 200 ms configuration: spacing 597 ms.

**Readout cycle** (`ReadGFrame`): fast shifts `ParallelFlushG` × `PreRowsG` (13.5 µs per
row in the file); `FlushRegister` × `ROIFLUSH`; `WindowLine` × `ROIROWS` (one slow row
read, `t_line`); fast shifts × `PostRowsG`. During integration no parallel clocks run.

**PreRowsG ≈ ROIROW.** Reading the rows below the ROI slowly would take
~1798 × 0.8 ms ≈ 1.5 s for the highest ROIs, against the 172 ms observed. They must be
fast-shifted.

**PostRowsG is open.** With the star at stamp row `s`, stamp rows below the star collected
their light in the previous cycle. They show a slow (bright) streak if
`s − j > PostRowsG`. A small `PostRowsG` (2–3) predicts a bright low-side streak in almost
every stamp. `PostRowsG = 2000 − ROIROW − ROIROWS` predicts one only for ROIs near the
top, as the `bias_streak` categories found (only small streaks for `ROIROW` 300–1500).
The examples in step 4 decide this.

**The file's pixel time is too slow.** The 400 × 400 configuration has 397 ms to read 400
rows, so `t_line` ≤ 0.99 ms, against 1.15 ms from the file's 2.5 µs `ReadPixel`. The real
`t_line` is measured from the data in step 3.

**Bias.** No overscan pixels, so bias comes from the stamp itself: a column bias from the
shutter-closed stamps, plus a per-row offset from star-free columns. Each row is read at a
different time, so a per-row offset also catches pickup at the line rate, which would
otherwise look like a temporal signal.

**Period and pixel time (2026-12-13).** A linear fit of `STMPTIME` against stamp index
(8 exposures on 20261113 and 20261127, 50–171 stamps each) gives a period of 222.02 ms
(range 222.00–222.04 ms) for 200 × 200 / 50 ms and 596.75 ms for 400 × 400 / 200 ms.
`STMPTIME` scatters 0.3–0.9 ms rms about the fit, so stamp times come from the fitted
clock, not each stamp's `STMPTIME`. Readout is 172.02 ms and 396.75 ms. Taking the fast
row shift (13.5 µs), row transfer (56 µs) and 509 columns per row from the file, the two
configurations solve to `ReadPixel` = 1.94 µs and fast serial shift = 0.91 µs, against
2.50 µs and 0.88 µs in the file. Then `t_line` ≈ 0.73 ms for a 200-column ROI, so the
slow streak spans 200 rows × 0.73 ms = 145 ms per stamp, sampled at 1.37 kHz. With 576
columns per row it is 1.83 µs and 0.81 µs; with 512 (Aaron: 509 plus 3 to the output
node), 1.93 µs and 0.91 µs.

## Bandwidth and sensitivity

- Slow streak: one sample per `t_line` (~0.73 ms), contiguous over ≤ 200 rows ≈ 0.145 s
  per stamp.
- PSF-crossing smoothing: σ_t = σ_PSF [rows] × `t_line` ≈ 2 ms. Amplitude transfer
  exp(−(2π f σ_t)²/2) = 0.45 at 100 Hz, 0.007 at 250 Hz (dimensionless). Practical band
  5–150 Hz.
- Target: ellipticity 0.05 at FWHM 0.7 arcsec needs a sinusoid amplitude ≈ 0.13 arcsec =
  0.65 guider px. The per-row streak x-centroid should be good to ~0.01–0.02 px.
- The streak x-centroid measures motion along the serial direction. A streak whose
  parallel shift runs along focal-plane y measures focal-plane x motion, and the reverse.

## Steps

0. `/start-study guider/streak_oscillation`; library skeleton.
1. Done: clone `sequencer-files`.
2. Done: header check (above).
3. Timing model in `rubinwork/guider_readout.py`: given ROI geometry, `ROIMILLI`, star
   row, `PreRowsG`, `PostRowsG` and `t_line`, return each stamp row's crossing time from
   `STMPTIME` and its dwell. Fit `t_line` and `PostRowsG` from example streaks: break rows,
   slow/fast flux per row (= `t_line` / fast-row time), slow-streak flux per row over star
   flux (= `t_line` / `ROIMILLI`).
4. Visit selection and examples:
   - Nights with the 200 × 200 / 50 ms configuration: 20260705–20260712, 20261106,
     20261113, 20261127 so far (weekly scan; check every night).
   - Visit cuts: PSF ellipticity > 0.1 (dimensionless), seeing < 1 arcsec, common whisker
     direction (coherence of per-detector e1, e2 across the focal plane), from ConsDB.
   - Guide stars: peak and flux per guider from the raw stamps, bright but below
     saturation (thresholds from `guider/guide_star_saturation`).
   - Parallel direction of each guider amplifier in the focal plane, from cameraGeom;
     want 2 bright stars per direction.
   - Figures: stamp images (log stretch), streak column profiles with the model's
     fast/slow regions and time axis.
5. Streak time series: streak-aware bias; per row, flux and x-centroid; rows to TAI;
   concatenate stamps; spectra 5–250 Hz with the PSF-crossing transfer shown. Controls:
   star-free columns, shutter-closed stamps.
6. Stop and evaluate with Aaron.

## Open questions

Answered by Aaron 2026-12-13: the timing comments in the `.seq` file are out of date;
trust the micro-code and the data. ITL segments have 509 columns plus 3 serial pixels to
the output node (512); the readout probably shifts all 512. There may be a clear before
the first stamp.

Still open, settled from the data in step 3:

1. Pixel read time. The micro-code slices sum to 2.48 µs per `ReadPixel`; the stamp
   period implies ≈ 1.9 µs. `t_line` is measured from the streaks.
2. Whether stamp 0 follows a clear.
