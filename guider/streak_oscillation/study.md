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

First pass (7 streaks, 4 nights): the slow readout streak gives the star's serial-direction centroid every 0.727 ms. In 8–250 Hz the motion is 7–13 mas RMS above photon noise, which alone would add ellipticity 2e-4 to 1e-3 (dimensionless) against visit values 0.11–0.18, so high-frequency image motion is not the source of the large ellipticity. A common signal near 44 Hz between two guiders is not yet explained.

## Log

### 2026-12-13 — started

Study created. Plan reviewed with Aaron: 200 × 200 px / 50 ms guider configuration only; every readout cycle shifts 2000 rows, so each streak pixel crossed the star's row once, at a time set by the sequencer. Stamp period 222.02 ms from a linear fit of `STMPTIME` (0.3–0.9 ms rms scatter about it).

### 2026-12-13 — readout model validated; first spectra

- **Readout model** (`rubinwork/guider_readout.py`, tests in `rubinwork/tests/test_guider_readout.py`): every cycle shifts 2000 rows, so each streak pixel crossed the star's row once, fast (13.5 µs dwell) or slow (`t_line` = 0.727 ms for 200 columns). `PreRowsG = ROIROW`, `PostRowsG = 2000 − ROIROW − ROIROWS`. With no tuning the model gives the slow and fast streak levels (F × dwell, to ~5–10%) and the slow-streak extent (e.g. R00_SG1, 20260628 seq 691: ends at row 69 = 110 − 41), and the 222.02 ms stamp period. Stamps 0–3 are shutter-closed; stamp 2's lower streak can show the shutter opening.
- **Visit selection** (`select_visits.py`, run `20261213_consdb_cuts`): 2149 science visits 20260601–20261212 with FWHM < 1 arcsec and e of the median moments > 0.1 (ConsDB `psf_ellipticity_median` is empty); whisker coherence |<e>|/<|e|> median ≈ 0.9 (dimensionless).
- **Guider survey** (`survey_guiders.py`, run `20261213_guider_survey`): 15,940 guider files of 1997 visits in the 200 × 200 px / 50 ms configuration, which is mixed with 400 × 400 / 200 ms within nights. Parallel transfers run along focal-plane x for R00_SG0, R04_SG1, R40_SG1, R44_SG0 and along y for the other four.
- **Saturation** is a plateau at 45–60k ADU above bias (45–70k by amplifier; C00, C07, C10 higher); no star in 10,446 clean files exceeds 90k ADU above bias. The 40000 ADU RubinTV value is not the saturation level.
- **R40 readout corruption**: on 20261126–20261201, 243 visits have ≥ 3000 corrupted pixels in the shutter-closed stamps, in 230 of them on both R40 guiders: values at bias + 2^13…2^17 ADU (flipped high bits), up to 260310 ADU raw. Flag: `n_corrupt_closed`. Separately, R04_SG1 at some ROI positions has a fixed bright defect (~76k ADU above bias, columns 1–8).
- **Slow streaks are rare**: they need the ROI within ~200 rows of a segment edge; 209 of 1795 bright unsaturated stars have ≥ 30 slow rows, and no visit has 2 per parallel direction (7 visits have 1 per direction).
- **Spectra** (`streak_spectra.py`, runs `20261213_spectra`, `20261213_spectra_ctrl`; fixed pattern per row removed): x-centroid ASD ≈ 2 mas/√Hz from 8 to ~40 Hz, a cliff at 45–60 Hz, photon floor 0.09–0.21 mas/√Hz above ~100 Hz (matches 12,000 e- per row and σ_PSF ≈ 300 mas). Same shape on R40_SG1 (20260708) and R04_SG1 (20260626). Band RMS 8–250 Hz above floor (`band_rms_coherence.py`): 7.0–13.1 mas, giving e = 1.8e-4 to 9.8e-4.
- **Coherence** R40_SG1 (focal-plane y) vs R44_SG1 (x), visit 2026070800027, 131 segments of 68 ms (no-coherence level 0.008): 0.54 at 44 Hz, 0.28 at 59 Hz, 0.2–0.25 at 88–102 Hz, and 0.10–0.16 at 410–640 Hz. Controls (pseudo-centroid on star-free columns, side-band right − left) are ≤ 0.02 everywhere. The 400–600 Hz coherence cannot be image motion (PSF-crossing transfer ≈ 0.01), so a common artifact that needs the star is not ruled out; the 44 Hz signal is not yet attributable.

(Figures in runs `20261213_spectra` and `20261213_spectra_ctrl`; superseded by the 2026-12-14 survey figures.)

Next: explain the 400–600 Hz coherence; more pairs (same-axis and orthogonal; ROIROW ≈ 0 pairs overlap in time); stamp-concatenated spectra for 2–8 Hz; MTVMS accelerometers at 44 Hz; streak width (second moment) for PSF-shape oscillation.

### 2026-12-13 — rotator check; `guider_streaks` product built, not yet run

- Esteves rotator oscillation (`lsstcam_rotator_theta.pdf`, kept local, not in git): 0.3–0.5 Hz, δθ 0.77 arcsec RMS, ≈ 25 mas RMS arc at the guiders. Outside the streak band (segments ≤ 145 ms, mean removed, so ≥ ~8 Hz); it explains none of the 8–250 Hz power. A rigid rotation or translation gives 0° or 180° between guiders; the 44 Hz coherence phase is 45°, to recheck with the serial-axis signs now in the census.
- Product design agreed with Aaron (`products_proposal.md`): keep raw cutouts; selection as proposed; nights from 20260601, June both configurations, later 200 × 200 / 50 ms only; streak tables go into `value_added`; `visit_telemetry` to be extended to today.
- `rubinwork/guider_streak.py` (extraction library) and `rubinwork/products/guider_streaks/` (variant `v1`; builder `builders/build_night.py`; `submit_nights.sh` Slurm array; tests incl. a sinusoid-recovery check of the spectra) committed `ad823a7`. Welch segments 32, 64, 128 rows (23, 47, 93 ms). Amplifiers with < 3 saturated stars use a 45,000 ADU default plateau, which rejects some bright stars (e.g. 20260626 seq 600 R04_SG1).
- 72 nights 20260601–20261212, 47,989 exposures (≈ 384,000 guider files). Nights files: `guider/logs/guider_streaks_nights_20260601_20261212.txt` and `..._test.txt` (20261127).

Next: Aaron's OK for the one-night test job, then the 72-night array; then the `value_added` `guider_streak` and `guider_streak_pairs` tables.

### 2026-12-13 — `guider_streaks` v1 built, 72 nights

- Saturation levels from `guider/guide_star_saturation` (interior ~50,800 ADU, end amplifiers ~60,000 ADU above bias) went into the v1 selection before the build (`415dc45`).
- Slurm jobs 49777926 (test, 20261127, 5.5 min on 4 CPUs) and 49778094 (71 nights, all COMPLETED). 384,647 guider files of 48,118 exposures; **4681 selected streaks in 4040 visits** (x serial axis 2470, y 2211; upper 2447, lower 2234); 2609 in June, 1403 July, 669 Oct–Dec. Cutouts 8.3 GB.
- Rejections: faint 174,185; other configuration 122,724; no slow streak 44,676; saturated 16,126; corrupt 13,188; edge 7050; error 1569; not isolated 145.
- `corrupt` mixes two things: R40 flipped bits (both guiders, 20261126–20261201, 234–633 files per guider per night) and the fixed R04_SG1 bright defect (28–232 files every night).
- 1560 files failed the stamp-clock fit (`LinAlgError`, SVD did not converge), mostly 20260608, 20260609, 20260703, 20260712, 20260714; 9 had no stamps. To fix with a guard and an in-place rebuild of those nights.
- Only 347 visits have streaks on both serial axes, and 3 have ≥ 2 on each, so per-visit rigid-body fits will be rare; per-guider statistics are the main use.

### 2026-12-13 — guider configurations by date; v1 extended back to 20260222

- Science guiding, from raw headers: 400 × 400 px / 200 ms with ROIROW fixed at 800 (ROICOL 56, amplifiers C00 and C07) from 20250422 through 20260221; 200 × 200 px / 50 ms from 20260222 on, except 20260419 (400 × 400).
- The readout model gives no slow rows for any star row in a 400 × 400 ROI at ROIROW 800. A slow streak needs the ROI within about ROIROWS of a segment end. The 2025 data cannot add streaks; sampled files all had `n_slow_hi = n_slow_lo = 0`.
- Since 20260601, 400 × 400 files (172,739) are calibrations (flat, dark, CBP, acq) at the same fixed ROI; 587 science exposures, 16 files with any slow row; none was selected in June.
- v1 now starts 20260222, keeps 400 × 400 on every night, and reads raw zips (`/sdf/data/rubin/lsstdata/offline/instrument/LSSTCam`) for files the Butler does not list or no longer serves. The clock-fit errors were files of one stamp; the census now stops before the fit for files of fewer than 5 stamps (`3a8cae5`).
- To run: 87 new nights 20260222–20260531, and an in-place rebuild of the 17 nights with errors.
- Built (Slurm 49795108, 49795109, 49819306): 159 nights 20260222–20261212, **13,664 selected streaks in 11,553 visits**; 54 are 400 × 400 files at a segment end (ROIROW 0–1 or 1598–1599). 20260408 and 20260409 have no guider files. 48 errors remain: 6 exposures of 20260226 (seq 218–223) whose files are gone from both the Butler and the raw zips. 20260326 needed the census memory bound (`7d80e2b`); peak 3.2 GB.

### 2026-12-14 — value_added tables and the survey of all streaks

- `value_added` tables `guider_streak` (13,664 streaks) and `guider_streak_pairs` (1250 pairs in 1071 visits), `84440a8`; in snapshot 20261214. The nightly update now runs the builder with `--missing`.
- Survey run `20261214_streak_survey` (`code/streak_survey.py`), 12,958 good streaks (not an R40 bit-flip night, control 40–60 Hz band RMS < 2 mas).
- Combined ASD of the serial-direction centroid ([figure](figures/combined_asd_xc.png)): a plateau of 2–3 mas/√Hz from 10 to 40 Hz, a steep fall from 45 to 90 Hz, then the white floor (0.25 mas/√Hz). The same for x and y serial axes. Resolution is 10.7 Hz (128-row segments, 2170 streaks) at best; a stamp's slow run caps the segment length.
- Median band RMS above the floor [mas]: 10–20 Hz 6.6, 20–40 Hz 9.2, 40–60 Hz 6.7, 60–100 Hz 2.7, 100–250 Hz 0.8. Median ellipticity equivalent 3.2e-4 (dimensionless) against median visit PSF |e| 0.073: this motion is not the ellipticity.
- No telemetry dependence: 20–40 Hz band RMS vs top-ring wind Spearman rho = +0.02, outside wind −0.07, elevation +0.19, louvers +0.24, visit |e| +0.07 (n = 8765).
- Pairs: median coherence for parallel serial axes 0.77 (20–40 Hz), 0.74 (40–60 Hz), 0.30 (60–100 Hz), 0.00 above 100 Hz; perpendicular axes 0.12, 0.10, 0.05; controls 0.004. Coherent pairs (> 0.5) have phase 0 deg for the same serial sign and 180 deg for opposite signs, median offset 3.8 deg ([figure](figures/pair_phase_coherent.png)): a rigid translation of the whole image below 100 Hz.
- The earlier 400–600 Hz coherence (0.10–0.16, visit 2026070800027) is gone once the per-row fixed pattern is removed: 400–600 Hz pair coherence median 0.00. It was the readout-locked pattern.
- Animations (`code/streak_animation.py`, run `20261214_streak_animation`): `streak_upper.gif` (2026033000115 R00_SG0, ROIROW 1), `streak_lower.gif` (2026060400139 R44_SG0, ROIROW 1796) and `streak_middle.gif` (2026062500352 R00_SG0, ROIROW 970), 32–42 s and 2.0–2.8 MB each. A charge simulation (star light only) with the shift times of `rubinwork.guider_readout`, ending with model vs data stamp, the flux time history, the centroid vs time and its ASD. Slow-streak level data / model = 0.88 (dimensionless) for the upper case: the Gaussian model PSF puts more flux in ±4 columns than the real one. In the middle case the packets on the star's row do collect 0.727 ms each during the slow reads, but they end the cycle at amplifier rows 30–229, outside the ROI, and are dumped.
- Animations revised (`1178a16` and after): purple is deposited charge, cyan the star's light; dashed outlines follow this stamp's and the next stamp's packets; the ASD end panel compares the streak (128-row segments, raw and floor removed) with the 200 good streaks of closest white floor. The lower example (brightest good streak, floor 0.093 mas/√Hz, 1st percentile) lies inside that subsample's 16–84 % band below 100 Hz.
- Gapped-series spectrum, tried on the lower example (22,440 samples over 29.2 s, Lomb–Scargle, no taper): the sampling window has a 0.70 sidelobe at 4.504 Hz (the stamp rate) and more at 9.0 and 13.5 Hz, and the untapered slow wander (69 mas RMS below 2 Hz) leaks into all frequencies, so 10–600 Hz comes out 3.0× the Welch ASD. For the broadband spectrum Welch stays; the long baseline is worth using for a narrow-line search (taper per stamp, stack fine-resolution power over streaks). Next step.
- Considered, not done: a full-run spectra variant (one tapered segment per stamp's whole slow run, zero-padded to 256 rows); about 8 Hz instead of 10.7 Hz resolution, not worth a new variant now. Noted in `variants.yaml`.
- Narrow-line search (`code/line_search.py`, run `20261214_line_search`, 3000 random good streaks): per streak a Lomb–Scargle periodogram of the whole gapped series (each stamp's run de-meaned and Hann-tapered), 8–300 Hz on a 0.01 Hz grid, divided by its 6 Hz running median (line-to-continuum ratio R). Calibration: 1 mas injected at 63.37 Hz gives R = 20, aliases at ±4.504 Hz 14 and 11.
- **A 25.02 Hz line** (25.0186 ± 0.0066 Hz over 741 streaks; or its alias 29.52 Hz, which is the stronger member in 460 streaks against 855 for 25.02): mean R 237 in the stack of serial-x streaks, flat (R ≈ 1) in the star-free control. Mostly along DVCS x: 136–168 strong streaks on each serial-x guider (R00_SG1, R04_SG0, R40_SG0, R44_SG1) against 28–35 on each serial-y guider. Present in 55–100 % of serial-x streaks every week from 20260222 to 20260413, then in 0 of 85 sampled streaks from 20260427 on (the sample is thin from 20260420 to 20260524). Amplitude, sinusoid fit on 60 serial-x streaks: median 15.0 mas (16–84 % 9.5–19.4 mas), an ellipticity equivalent of about 3.5e-4 (dimensionless) for sigma_PSF 0.4 arcsec.
- Animation PSF: a circular double Gaussian fitted to the star's column profile (core sigma 1.7–3.4 px, wing 4.7–6.7 px, core fraction 0.67–0.89), kernel to 5 sigma, and the flux rate corrected for the streak light inside the measurement box; the slow-streak level of the upper example is now data / model = 1.01 (median, dimensionless; 0.88 with the earlier truncated single Gaussian). The intro shows the amplifier at 1:1; a 1:1 inset follows the charge around the star.
- Primer on PSD, ASD and band RMS, with the streak numbers: [time_spectrum_primer.md](time_spectrum_primer.md).

### 2026-12-14 — narrow-line search, all streaks

- Slurm job 49840010, 23 min: `line_search.py` on all 8722 good streaks with >= 64 slow rows (run `20261214_line_search`, replacing the 3000-streak first pass).
- **25.02 Hz** (25.0184 ± 0.0062 Hz, 2147 streaks with R > 200), mostly along DVCS x: in 98.9 % of serial-x streaks in February, 77 % in March, 61 % in April; last seen 20260423 (5 of 5 streaks), then in none of 228 serial-x streaks 20260526–20260531 and none in May or June; back at lower incidence later (8.5 % of serial-x streaks in July, 12 % in November, 19 % in December).
- **44.10 Hz** (or its alias 39.59 Hz, which has the higher median R, 70 against 63): frequency wanders, ±0.11 Hz between streaks; absent in February, in 5–27 % of streaks March–May, 30–63 % June–December, on both serial axes. This is the 44 Hz coherence of visit 2026070800027.
- **Stamp-rate harmonics** 18–21 × 4.504 Hz (81.07, 85.57, 90.07, 94.58 Hz, ±0.03 Hz) in 10–45 % of streaks in every month, none in the star-free control: locked to the readout, not image motion; most likely a star-dependent pattern locked to the readout that the per-row median does not remove.
- PDF `line_search.pdf` in the run directory.

### 2026-12-14 — narrow lines: true frequency, amplitude, rigid motion

- `code/line_phase.py`, Slurm job 49844066 (37 min), run `20261214_line_phase`: per streak with a line peak (R > 50), a least-squares sinusoid on the whole gapped series (per-stamp quadratic projected out of data and model) at each comb member f + k × 4.504 Hz above 15 Hz; the member explaining the most variance is the true frequency. Injected 5 mas lines at 27–74 Hz were recovered at the right member (A 4.2–5.3 mas).
- **25 Hz line, 3889 streaks:** true frequency 25.019 Hz (16–84 % 25.012–25.022) in 3851 streaks (99 %); subtracting that one sinusoid removes every copy (11.5–43.1 Hz). Amplitude A median 14.0 mas (16–84 % 7.6–19.8), 16.8 mas on serial-x guiders and 9.1 mas on serial-y; monthly median 15.1, 15.8, 12.0 mas in February–April, 7.6–9.2 mas in July, November, December. It carries a median 0.50 (16–84 % 0.20–0.75) of the streak's 20–150 Hz centroid variance above the floor; ellipticity equivalent per axis median 2.6e-4 (dimensionless).
- **35 Hz line, 3938 streaks:** true frequency 35.13 Hz (16–84 % 35.01–35.24) in 65 % of streaks, its copy 39.6 Hz in 31 %: less certain, because the line is split (peaks about 0.2 Hz apart) and wanders, and one sinusoid removes only about half of each copy. A median 5.2 mas (3.7–7.9), 4.2 mas on serial-x and 6.6 mas on serial-y; steady from February to December; 0.12 of the 20–150 Hz variance; ellipticity equivalent 4.7e-5.
- **Rigid translation.** Same-visit guider pairs with parallel serial axes, sign-corrected: 25 Hz, 194 pairs, phase difference median 6 deg (98 % within 30 deg), amplitude ratio median 0.97 with 0.06 dex scatter; 35 Hz, 134 pairs, 12 deg (86 % within 30 deg), ratio 0.98, 0.06 dex. Perpendicular pairs: 25 Hz phase difference median 138 deg, 35 Hz 40 deg. In 32 (25 Hz) and 12 (35 Hz) visits with the line on 3 guiders, a translation alone explains the sign-corrected motion (median unexplained fraction 0.00 and 0.01; rotation term median 1.8 and 1.3 mas at 300 mm). Median translation amplitudes: 25 Hz Tx 18.9, Ty 9.3 mas; 35 Hz Tx 3.7, Ty 7.3 mas.
- Image centroid RMS from the lines when present (A/√2 per axis, combined): 25 Hz about 11.9 mas along DVCS x and 6.4 mas along y, 13.5 mas in 2-D; 35 Hz about 3.0 and 4.7 mas, 5.5 mas in 2-D.
