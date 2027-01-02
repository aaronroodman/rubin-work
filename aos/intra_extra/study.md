---
study: intra_extra
topic: aos
status: active
question: "Why do intra- and extra-focal donuts differ, in Danish blur (intra larger by about 0.34 arcsec), in Z11 and Z14, and in the spider and pupil-edge shadows, when a static pupil would make them mirror images?"
answer: "Not a static pupil or model mismatch: the blur difference (median +0.3440 arcsec, n 873 FAM triplets) tracks camera-body minus M1M3 air temperature (Spearman rho -0.7828), v1000 cuts the giant-donut Z11 split from 0.81 to 0.37 um of wavefront, and diffraction gives about one third of it. A phase that flips sign with focus (a thermal strip or a turned-down M1 edge) is the open candidate."
uses:  # the blur notebook reads value_added; its FAM blur comes from blitz_reader on danish_1_3_test raws, not a product build
  value_added: v1
started: 2026-06-12
---

# `intra_extra`: intra- against extra-focal donuts: blur, Z11 and the pupil edges

> **Code:** the library `rubinwork.giant_donuts` (stamps, danish fits through blitz,
> masks, radial profiles, spider tracing) and `rubinwork.fresnel` (Huygens donuts) ·
> **Notebooks:** `notebooks/` (giant-donut profiles, blur offset, the two 4 mm Huygens
> notebooks), `notebooks/archive/` (the June pupil-mask and diffraction notebooks) ·
> **Write-ups:** [`intra_extra_phase_strip.md`](intra_extra_phase_strip.md) (symmetry
> constraint and phase-strip hypothesis), [`giant_donuts_pupil_findings.md`](giant_donuts_pupil_findings.md)
> (danish against Batoid pupil masks) · **Handoffs, now Log:**
> [`item7_giant_donuts_handoff.md`](item7_giant_donuts_handoff.md),
> [`blur_intra_extra_handoff.md`](blur_intra_extra_handoff.md)

## Question

Why do intra- and extra-focal donuts differ, in Danish blur (intra larger by about 0.34
arcsec), in Z11 and Z14, and in the spider and pupil-edge shadows, when a static pupil
would make them mirror images?

An intra-focal donut is the reflected extra-focal donut of the optic with the opposite
pupil phase (`intra_extra_phase_strip.md`, "Symmetry constraint"). So a static amplitude
error, a static aberration or a detector height cannot make the two sides differ; it takes
a phase that changes sign with focus, a departure from the single-pupil model, or an
asymmetry in the analysis.

## Current answer

- **The blur difference is real, not constant, and thermal.** Over 873 Danish 1.3 FAM
  triplets (15 nights, 20260315–20260619) the median intra − extra blur is +0.3440 arcsec,
  intra larger in 0.9954 of them (dimensionless). Camera body minus M1M3 air is the
  strongest single driver (Spearman rho −0.7828 full sample, −0.2934 within night).
- **Z11 split on giant donuts:** fitting the 20251023 pair (seq 337 extra, 340 intra)
  through blitz, v1000's pupil cuts the intra − extra Z11 split from +0.8145 to +0.3725 µm
  of wavefront against v3.14. Diffraction gives about one third of the split (+0.10 µm in
  unpaired fits of simulated donuts, `notebooks/archive/wfs_diffraction.ipynb`).
- **The extra-focal ring is an OPD signature:** flux is moved radially in opposite
  directions on the two sides, peaking at normalized radius 0.648, just outside the inner
  pupil edge (difference −0.3330, dimensionless normalized flux).
- **A turned-down M1 inner edge gives the right sign:** 50 nm over 5 cm gives +0.82 /
  −0.34 arcsec of extra blur intra / extra in quadrature (Huygens simulation, 4 + 4 mm
  defocus), stronger than the 0.41 arcsec observed.
- **Open:** whether a thermal strip along the vanes and edges, or a static edge, makes the
  phase. The pass 6 vane-shadow result in [`../giant_donut_pupil`](../giant_donut_pupil/summary.md)
  (a +0.10 to +0.15 µm optical-path strip along the vanes matches the shadow widths) points
  the same way.

The unpaired FAM Zernike version of this question is the separate study
[`../unpaired_intra_vs_extra`](../unpaired_intra_vs_extra/study.md). The Z11/Z14 split in the
corner sensors is recorded in [`../cwfs/cwfs.md`](../cwfs/cwfs.md).

## Log

### 2027-01-01 — corner Z11 against thermal telemetry

Corner Z11 against thermal telemetry (Aaron, 2027-01-01). `code/z11_thermal.py`, commit `a8b09dc8`, run `20270101_z11_thermal`. 42,663 science visits, 72 nights, 20260420–20261212; corner means, relative to Batoid; thermal quantities as `cwfs_blur_intra_extra` (value_added camera body and M1M3 quadratic-in-radius; ConsDB air and truss via `join_consdb`, M1M3 air = TS1-A). Three-quantity Huber model (camera body − M1M3 air, M1M3 quadratic, camera air − M1M3 air), 5 folds by whole night.

| target | held-out nMAD, thermal model / constant | fraction removed | nightly medians vs model, Spearman rho (72 nights) |
|---|---|---|---|
| blur difference intra − extra | 0.0869 / 0.1580 arcsec | 0.45 | +0.873 |
| Z11 split intra − extra | 0.0270 / 0.0301 µm | 0.11 | +0.432 |
| Z11 intra (SW1) | 0.0656 / 0.0642 µm | −0.02 | +0.019 |
| Z11 extra (SW0) | 0.0584 / 0.0584 µm | 0.00 | +0.124 |
| mean blur | 0.2811 / 0.2772 arcsec | −0.01 | −0.096 |

- The blur-difference result of `cwfs_blur_intra_extra` reproduces on these visits (0.0869 arcsec there and here).
- **No thermal dependence of the intra-focal Z11 on its own.** Out of fold the thermal model does worse than a constant; the largest single-quantity correlations are with outside air (Spearman rho −0.34), which vanish within night (rho −0.01): seasonal.
- **The split follows blur, and thermal only through the blur difference.** Held-out nMAD of the split: constant 0.0301, thermal 0.0270, blur (mean and difference) 0.0190, both 0.0184 µm. With blur in the fit the thermal coefficients shrink (camera body − M1M3 air −0.0164 → +0.0014 µm per deg C); the blur terms stay −0.0485 ± 0.0002 (mean) and +0.0538 ± 0.0006 µm per arcsec (difference).
- **A common seasonal Z11 on both sides.** Against outside air both sides fall alike (intra −0.0072, extra −0.0079 µm per deg C; rho −0.34, −0.43), and not within night; it cancels in the split.

Reading: the thermal dependence of the split is only the thermal dependence of the blur difference; the intra-focal Z11 offset itself depends on seeing (mean blur, −0.061 µm per arcsec), not on the telescope's thermal state. The extra-focal Z11 is nearly blur-independent (−0.0075 µm per arcsec) and sits at Batoid (median −0.005 µm); that, not a thermal law, is the case for using extra-focal Z11 only. The FAM tables fit intra and extra as pairs, so the MIW would need an extra-only FAM fit for that.

### 2027-01-01 — corner Z11 split against blur, elevation and rotator

Corner Z11 intra/extra split against blur, elevation and rotator angle (plan approved by Aaron 2027-01-01). `code/z11_split_blur.py`, commit `94c332cf`, run `20270101_z11_split_blur`. cwfs_science `d14-sparse_ext20261219`, 46,329 science visits 20260420–20261219; split = Z11(SW1, intra) − Z11(SW0, extra), each relative to its Batoid intrinsic, OCS.

- **The split is the same at every corner and in every band**: R00 +0.157, R04 +0.153, R40 +0.154, R44 +0.148 µm (nMAD 0.028–0.031 µm); bands +0.122 (u) to +0.170 µm (z).
- **It lives on the intra-focal side and shrinks as blur grows.** Binned corner-mean medians: from +0.18 µm at a mean blur of 0.65 arcsec to +0.11 µm at 1.95 arcsec; the extra-focal Z11 stays within ±0.015 µm throughout. Huber on mean blur: split −0.0528 ± 0.0003 µm per arcsec (Pearson r −0.411, Spearman rho −0.662), intra side −0.0614 ± 0.0009, extra side −0.0075 ± 0.0008. Within night: split −0.0443 ± 0.0002 (rho −0.618).
- **It grows with the intra − extra blur difference** (median +0.187 arcsec): +0.0776 ± 0.0006 µm per arcsec alone (rho +0.434); with both terms, mean blur −0.0472 ± 0.0002 and blur difference +0.0611 ± 0.0004 µm per arcsec (within night −0.0431, +0.0356). The same at all four corners (blur difference +0.047 to +0.066).
- **Not elevation, not rotator.** With both blur terms as controls: elevation −0.0016 ± 0.0001 µm per 10 deg (within night −0.0007), rotator angle −0.0000 ± 0.0000 µm per 10 deg (within night −0.0002); |r| ≤ 0.07.
- **Z14 split** −0.041 µm (corner mean), tied to the blur difference (−0.0785 ± 0.0009 µm per arcsec), not the mean blur.
- **FAM** paired DZ(k1, Z11): −0.155 ± 0.008 µm per arcsec of mean blur, −0.107 ± 0.008 per arcsec of blur difference (FAM blur difference median +0.332 arcsec).

Reading: an intra-focal Z11 offset that is largest for sharp donuts and washes out with seeing is what a fine pupil-plane feature that the Danish model lacks would give, one whose sign follows the side of focus; it fits the open candidate here (a phase that flips sign with focus, a thermal strip or a turned-down M1 edge) better than a real wavefront term, which would not depend on seeing. The added dependence on the blur difference ties it to the same thermal driver as the blur split (camera body − M1M3 air, `cwfs_blur_intra_extra`); that test is next if Aaron wants it.

### 2026-10-23 — backfilled from docs and history

Built in the phase 5 conversion (decision 6) from four lines of work:

- **Giant donuts, item 7** (2026-10-04 to 10-06): `item7_giant_donuts_handoff.md` and
  `notebooks/giant_donut_radial_profiles.ipynb`, formerly `wfs/`. The code is the library
  `rubinwork.giant_donuts` (commit `c7f1325`), which `aos/giant_donut_pupil` also imports.
  Settled: the 4 + 4 mm split (Trim ±4000 µm on both hexapods against seq 336), the Z11
  split numbers above, the ring.
- **Pupil masks and diffraction** (2026-06-12 to 06-17): `giant_donuts_pupil_findings.md`
  and the three notebooks in `notebooks/archive/`. danish's circle mask matches Batoid to
  99.5 % (dimensionless area fraction) when model and defocus match.
- **Phase strip** (2026-10-09 to 10-18): `intra_extra_phase_strip.md` and the two
  `optics_fresnel_hexapods_4mm` notebooks, formerly `optics/`. They import
  `rubinwork.fresnel` (commit `08f7479`).
- **Blur offset** (2026-10-03 to 10-06): `blur_intra_extra_handoff.md` and
  `notebooks/blur_intra_extra_offset.ipynb`, formerly aos `fam_processing`.

Outputs copied into `output/`: `blur_intra_extra/` (from
`aos/output/fam_processing/blur_intra_extra/`), `giant_donuts/` and the
`wfs_giant_donut_*.pdf` (from `wfs/output/`). The notebooks now write there.
`aos/unpaired_intra_vs_extra` still reads the blur cache from the old aos path.

Next, from the handoffs: the M1 inner-edge perturbation refit (item 7 step 7); the
thermal vane study; the Z11/Z14 corner split against the giant-donut split.
