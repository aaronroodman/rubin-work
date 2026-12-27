---
study: psf_vs_cwfs
topic: optatmo
status: parked
question: "Does a Double-Zernike plus atmosphere fit to stellar PSF moments recover the same wavefront as the corner wavefront sensors?"
answer: "Only focus agrees: the PSF-fit v1 (Z4) against CWFS has a robust slope 0.81 (dimensionless, PSF fit per CWFS), intercept +0.074, over about 924 FAM in-focus visits; v-modes above focus sit at noise level."
uses: {}  # reads the danish_1_2 FAM visits and the MIW from the old aos/output tree, not through the catalog
started: 2026-07-09
---

# `psf_vs_cwfs`: the PSF-moment wavefront fit against the corner sensors

> **Code:** `code/`, library `rubinwork/optatmo/`, products `psf_star_moments`, `optatmo_fits` · **Output:** `output/`; the 2026-08 campaign is `output/20260910_famcwfs_prod/`, its inputs (old corner tables and SVD basis) `output/20260815_famcwfs_inputs/`
>
> New visits go through the products: `psf_star_moments`, then `optatmo_fits` (`optatmo/README.md`). The old campaign scripts (`campaign.py`, `fit_optatmo.py`, `ensemble_corners.py`, `extract_cwfs.py`, `consdb_cwfs.py`, `build_svd_local.py`, `dump_ofc_raw.py`, `plot_data_model.py`, `pipelines/`) read and write `optatmo/data` and `optatmo/output`, which no longer exist; they record the 2026-08 campaign and do not run as they stand. `compare_rerun.py`, `refit_diag.py`, `validate_refactor.py` and `plot_whiskers_frames.py` read the moved runs and the products.

## Question

Does a Double-Zernike (DZ) wavefront on top of the measured intrinsic wavefront (MIW), plus an atmospheric kernel and a constant moment offset, fitted to stellar 2nd to 4th-order HSM moments, recover the same wavefront as the corner wavefront sensors (CWFS)?

## Current answer

Only focus agrees. Over campaign `famcwfs_prod` — about 924 FAM in-focus visits fitted, 17 nights, day_obs 20260315 to 20260513, plan `focus_then_full` — the PSF-fit v1 (Z4) against the CWFS v1 has a robust Huber slope of 0.81 (dimensionless, PSF fit per CWFS) and intercept +0.074 µm of wavefront. V-modes above focus sit near noise. The working hypothesis is that the higher-order PSF wavefront is dominated by atmospheric turbulence, which varies over the field and so is not at the pupil.

## Log

### 2026-12-04 — summary PDF: corner Zernikes and data against model for three bases

`summary_refit_focal.py`, run `output/20261204_summary_refit_focal/summary.pdf`, from
`20261204_refit_focal` and a rerun of two visits that saved the model moments (Slurm
48671968, `20261204_refit_focal_detail`, costs equal to the first run to 1e-6). Corner
terms Z4 to Z26 for `old_long`, `k6_long`, `full_long`. Z16 and Z17 correlate negatively
in all three (Huber slope about -0.7, Pearson r about -0.25, n = 80), to check.

Model minus data rms per fitted bin (FWHM arcsec; ellipticity dimensionless; coma and
trefoil arcsec^3, |vector|; M22 arcsec^4), old_long / k6_long / full_long:

| visit | FWHM | ellipticity | coma | trefoil | M22 | atmosphere FWHM (arcsec) |
|---|---|---|---|---|---|---|
| 2026040400225 | 0.027 / 0.032 / 0.024 | 0.041 / 0.038 / 0.037 | 0.0016 / 0.0015 / 0.0014 | 0.0015 / 0.0020 / 0.0018 | 0.008 / 0.010 / 0.008 | 0.72 / 0.76 / 0.70 |
| 2026032500584 | 0.023 / 0.030 / 0.027 | 0.047 / 0.048 / 0.048 | 0.0018 / 0.0019 / 0.0020 | 0.0021 / 0.0019 / 0.0021 | 0.005 / 0.007 / 0.007 | 0.63 / 0.70 / 0.72 |

The bases differ by up to 0.09 arcsec in the atmosphere FWHM: optics and atmosphere
trade off in the PSF size.

### 2026-12-04 — with the Danish 1.2 start, the StateEstimator basis fits as well as the old one

`refit_diag.py --start old_table --rot old` (Slurm 48579405, one H200), run
`output/20261204_refit_focal`: the same 20 visits, started from the old Danish 1.2 corner
tables (`aggregateAOSVisitTableRaw`, `danish_1_2_0`; all 926 old tables are of this kind)
with the old rotator angle. ConsDB corner Zernikes come from the online Danish, an older
version that changes over time, so they are not used as a start any more (Aaron).

Final cost over the old fit's (dimensionless; median, 10th to 90th percentile):

| setting | modes from SVD over | wavefront in the fit | limit | cost ratio |
|---|---|---|---|---|
| old_300 | old file, focal k 1-6 | k 1-6 | 300 | 1.000 (1.000 to 1.001) |
| old_long | old file | k 1-6 | 5000 | 1.000 (0.996 to 1.000) |
| k6w6_long | StateEstimator matrix, k 1-6, 21 pupil terms | k 1-6 | 5000 | 1.000 (0.996 to 1.000) |
| k6_long | same | k 1-30 | 5000 | 1.013 (0.933 to 1.083) |
| full_long | StateEstimator (31 focal x 29 pupil) | k 1-30 | 5000 | 0.990 (0.910 to 1.190) |

Corner Z4 against the Danish 1.2 corners minus MIW (n = 80 corner values; Huber slope,
dimensionless; Pearson r; Spearman rho): old fit 0.80, 0.70, 0.68; old_long 0.80, 0.69,
0.67; k6_long 0.78, 0.73, 0.71; full_long 0.84, 0.78, 0.79; the product (ConsDB start)
0.56, 0.44, 0.56.

- `old_300` reproduces the old fits on all 20 visits: cost within 0.2%, max |dA| median
  3.4e-4 (unit-norm amplitude). `k6w6_long` equals `old_long` (cost to 2e-7, relative).
- The focal terms do not matter: `k6_long` and `full_long` differ from the old basis by a
  few percent in cost, either way, and `full_long` has the best Z4 agreement.
- So the product's worse agreement came from the ConsDB start, not the basis; the
  2026-12-03 conclusion "the basis" was wrong. With the ConsDB start the new basis settled
  elsewhere while the old basis did not, so the cost has more than one minimum.
- The fit is not just keeping its start: corner Z4, fit minus start, nmad 0.22 µm
  (`full_long`), against start minus CWFS 0.03 µm.

Next: an `optatmo_fits` variant that starts from the Danish 1.2 corners.

### 2026-12-03 — refit diagnostic: the basis, not the inputs or the iteration limit

`refit_diag.py` on one H200 GPU (Slurm 48512174, preempted after 4 visits; 48549413
resumed), run `output/20261203_refit_diag`: 20 FAM in-focus visits, new inputs (product
stars, ConsDB rotator and corner start), refit three ways. One fit takes 17 s (old basis)
to 35 s (new basis) median on the GPU. Long fits all converged; the new basis needs a
median 505 iterations, the old 269.

Final cost over the old `famcwfs_prod` cost (dimensionless, median; 10th to 90th
percentile): new product 1.053 (0.90 to 1.41); new basis converged 1.017 (0.90 to 1.41);
old basis, limit 300, 0.984 (0.92 to 1.09); old basis converged 0.984 (0.88 to 1.09).

Corner Z4, PSF fit against CWFS minus MIW (Huber slope, dimensionless; Pearson r;
Spearman rho; n = 80 corner values): old fit 0.79, 0.70, 0.68; old basis new inputs
0.76, 0.64, 0.63; new basis converged 0.62, 0.50, 0.57; new product 0.55, 0.43, 0.55.

So the new inputs change little, convergence recovers a little, and most of the loss is
the basis, though the two spans differ in only a few weak directions (entry below). Next:
a `StateEstimator` basis whose SVD uses focal k 1 to 6 only, as the old one did, or the
new basis with more modes so that its span holds the old one.

### 2026-12-03 — the old and new bases span nearly the same space

Of the 34 new v-modes, only v26 has much power above focal k 6 (19% of its column
power, dimensionless); v32 has 3% and the rest 1% or less. Principal angles between
the old and new 34-mode subspaces (double-Zernike coefficient space): 32 are 0 to 30 deg
(24 under 8 deg), and 2 are 87 and 89 deg. So the two bases differ in two weak, high-index
directions, not in v1 or the low modes. The rotator angle changed too: ConsDB minus
`fam_tables`, median -0.22 deg, 1st to 99th percentile -0.61 to +0.57 deg (926 visits).
The worse agreement with the CWFS is then more likely non-convergence (96% at the
iteration limit) or the new ConsDB start than the basis. `refit_diag` (Slurm 48512174)
tests that.

### 2026-12-03 — rerun with the StateEstimator basis fits less well than the old one

Slurm 48352752 refit the 926 `famcwfs_prod` visits into `optatmo_fits` `se50_34-ftf`
(all done); `compare_rerun.py`, run `output/20261203_compare_rerun`. The rerun does not
reproduce the old fits:

- The full stage stops at the 300-iteration limit in 96% of visits (old fits: 42%).
- Final cost, new over old (dimensionless, 907 visits with both): median 1.045, 5th to
  95th percentile 0.87 to 1.41.
- Z4 against the CWFS corners (Huber; n = 3627 old, 3684 new corner values): slope 0.81
  old, 0.69 new (dimensionless, PSF fit over CWFS); Pearson r 0.81 old, 0.65 new;
  Spearman rho 0.81 old, 0.68 new. Z5 and Z6 also correlate less; Z7 and Z8 are about
  equal.

Two causes are open: no convergence at 300 iterations, and the new basis spanning a
different 34-mode subspace (all focal terms rather than k up to 6). Next: refit a few
visits with no iteration limit; this needs the GPU fit, since one CPU fit already takes
about an hour.

### 2026-12-03 — frame check: star images modelled from the corner wavefront alone

A test of the frames with no fit to the stars. Visit 2026051800364 (i band, science,
`pairs_iz_33.0`) has CWFS mean deviation Z4 +4.28 µm, astigmatism 3.02 µm, coma 1.63 µm,
blur 0.76 arcsec and camera rotator -30.6 deg, so its stars are mini-donuts whose shape
changes across the field (`code/frame_check_gallery.py`, run
`output/20261203_frame_check_gallery/`, one star per raft, 21 rafts). All 189 science
CCDs have an identity pixel-to-DVCS Jacobian, so pixel stamps are DVCS images.

`code/frame_check_model.py` (run `output/20261203_frame_check_model/`): v-mode
amplitudes from the ConsDB corner Zernikes through `cwfs_vmode_amps` on the
`StateEstimator` basis, MIW + v-modes at each star's OCS position, Fraunhofer image
with a round von Kármán of 0.76 arcsec, mapped back to the pixel frame by the inverse of
the DVCS-to-OCS map. Residual sum((data - model)^2) / sum(data^2) per star (dimensionless):

| frame hypothesis | median | min | max |
|---|---|---|---|
| nominal (swap, then rotate by +rotator) | 0.147 | 0.091 | 0.632 |
| no swap (the 2026-08 bug) | 0.344 | 0.246 | 0.828 |
| rotation sign flipped | 0.801 | 0.600 | 0.927 |

The nominal frames give the lowest residual on 20 of 21 stars (count), and the model
donuts reproduce the data's orientation and asymmetry across the field by eye; the two
alternatives are visibly mis-oriented. The worst nominal star (R33_S11, 0.632) has a
neighbour in its stamp. What the model lacks is the data's frozen-turbulence speckle.
The wavefront and moment frames of the fit are consistent.

### 2026-12-02 — code split into a library and two products; rerun planned

The fit code is now the library `rubinwork.optatmo`, and the per-visit stars and fits are
the products `psf_star_moments` (variant `nv-s80-c45`) and `optatmo_fits` (variant
`se50_34-ftf`). The old campaign scripts are in `code/` and still run from `optatmo/`
against the old tree, which stays as the reference for validating the new code.

- **v-mode basis.** The fit now takes each v-mode's wavefront from the OFC
  `StateEstimator` (`rubinwork.optatmo.vmode_basis`), not from a hand-built SVD of the
  focal k 1 to 6 slab. The sensitivity matrix and normalization weights equal the old dump
  (max difference 0.0). New v1 = minus old v1 (cosine -1.0000, dimensionless); the v2/v3
  degenerate pair is rotated (cosine +/-0.26). The basis keeps all 30 focal terms: above
  k 6 they are small (at most 0.0195 µm per unit amplitude at k 7) but hold up to 18.6% of
  a column's power. The fit runs on unit-norm columns, as before, and reports
  `StateEstimator` amplitudes (v1 column norm 17.4 µm of wavefront).
- **Rotator angle.** ConsDB `physical_rotator_angle` for 899 of the 928 visits (count);
  the other 29 (all of 20260430 plus 2026051300128) have no ConsDB quicklook row and take
  the `fam_tables` `danish_1_2` `rotTelPos`, the old fits' source.
- **Initial state.** ConsDB corner Zernikes (`ccdvisit1_quicklook`) for every visit,
  replacing the Danish 1.2 corner tables. On 20260315 seq 200 the initial unit-norm v1 is
  -0.341 against the old +0.138 (dimensionless): the sign is the basis, the factor 2.5 the
  different CWFS source.
- `validate_refactor.py` refits one visit on the old inputs through the new library, to
  separate refactor differences from input differences. `compare_rerun.py` compares the
  rerun with the old fits per corner and Noll term, with the old corner tables as the
  common CWFS reference. The rerun list is `output/20261202_rerun_list/rerun_visits.txt`
  (926 visits, count).
- **Refactor check passed** (run `output/20261202_validate_refactor/`). 20260315 seq 200
  on the old inputs through the new library: stage 1 v-mode amplitudes identical
  (max |dA| 1.1e-16, unit-norm amplitude, dimensionless); stage 2 max |dA| 1.6e-4 against
  an rms amplitude of 0.143; final cost 1137.021318 against the old 1137.021324 (chi2 sum,
  dimensionless); atmosphere FWHM 0.533205 against 0.533203 arcsec. Run on w_2026_47; the
  old fits ran on w_2026_27.

### 2026-11-14 — seeing-dependence of spin-2 moments filed

Filed an ad-hoc GalSim study from 2026-06-29 that bears on this question: how far e1·T and
e2·T (T = Ixx + Iyy, arcsec²) move when only the seeing changes. PSF = Kolmogorov(FWHM
0.6 to 1.2 arcsec) convolved with an 8.36 m, 0.61-obscuration optic, 750 nm, Z4 to Z11
random (0.3 µm rms of wavefront), HSM adaptive moments at 0.2 arcsec/pixel. Scripts in
`code/seeing_moments/` (they write to the current directory; not converted to
`study_run`); figures and `seeing_moments_delta.npz` (1000 realizations) in
`output/20260629_seeing_moments/`.

- `seeing_moments_study.py`: Z4 fixed at 0.3 µm, 12 realizations.
- `seeing_moments_varyz4.py`: Z4 to Z11 all random, 16 realizations, colored by Z4.
- `seeing_moments_noise.py`: shot noise for a 17th-mag star with a 250 e-/pixel sky.
- `seeing_moments_delta.py`: change in e1·T, e2·T across the FWHM range, 1000 realizations.

No result was written up at the time. The seeing-driven drift is a systematic error for any
fit of wavefront to stellar moments that does not model the atmosphere's size exactly.

### 2026-10-24 — inputs moved to the products

`optatmo/code/` now reads the FAM visits and fits through the catalog, `fam_tables`
variant `danish_1_2`, instead of `aos/output/fam_processing/danish_1_2/`. The product's
`rotator_angle` differs from the old table by up to 0.858 deg (3017 of 3385 visits, count;
at most 0.110 deg on 20260513). Recorded results were not rerun: for most purposes the camera rotator angle only needs to be known to about 1 deg (giant donuts excepted), so Aaron accepted the change (2026-10-24). `extract_cwfs_sigma.py` still reads the `aos/cwfs`
study's `wfs_corner_compare.parquet`, allow-listed; there is no product for it.

### 2026-08-21 — backfilled from docs and history

Backfilled 2026-10-18 from the archived note `notes/claude-memory/optatmo-moments-project.md` (the answer lived only there), `optatmo/README.md` phase 3, and the commits to `f16d1ae`. Parked in the phase 5 triage.

- First pass, day_obs 20260513: only Z4 correlates, slope about 0.66 (dimensionless); Tikhonov regularization dropped (raised the moment cost, no gain in correlation); MIGRAD equals scipy L-BFGS-B, so use L-BFGS-B.
- A frame bug was fixed on the way: star positions and moments were rotated from DVCS to OCS without the DVCS to CCS swap, which reflected the wavefront.
- The CWFS corners come from ConsDB (`consdb_cwfs.py`); on 20260513 seq 25 they agree with the Danish table to ≲ 0.03 µm Z4 on R00, R04 and R44.
- `ensemble_corners.py` writes one row per visit, `ensemble_corners_alldays_stage_full.parquet` (old tree).

Not done: an M3-footprint stitching test of the turbulence hypothesis (designed, not built).

The fit code stays in `optatmo/code/` with the forward-model library; moving it waits for the library split (triage: the JAX model becomes `rubinwork.optatmo` or a topic library). Its reads of `../aos/output` are allow-listed section 2 violations.
