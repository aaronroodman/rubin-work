# Plan 3g: dropping corner mode 8 (the M2 dz / Cam dz pair)

> Status: proposed 2027-01-01, awaiting Aaron's approval.

## Why

In the 10-DOF hexapod corner recovery, mode 8 is M2 dz −1.00 with Cam dz +0.96. Its
singular value is 0.365 µm per normalized unit, against 34.9 for mode 1 (focus). It moves no
image, so pointing cannot constrain it, and bending does not mimic it. Small corner signals
the hexapods cannot otherwise fit are amplified along it: the M2 dz / Cam dz fight of about
±200 µm in the 10/10 and 22/14 + pointing LUTs (study Log, 2026-12-31). Before dropping it we
need to know what it costs in image quality, and whether it is real.

## Question 1: how much image quality does mode 8 carry?

`mode8_iq.py`, in this study:

1. **FWHM per unit of mode 8, over the whole focal plane.** Take mode 8's DOF vector, push it
   through the full-field DZ sensitivity (`fitted_smatrix sparse_with22`), and evaluate the
   wavefront's PSF FWHM contribution with `rubinwork.aos_fwhm.fp_fwhm` (focal-plane grid to
   1.75 deg, ts_wep `convertZernikesToPsfWidth`, quadrature over Zernikes). Report it
   against amplitude (M2 dz from 0 to 1000 µm with Cam dz at the mode's ratio), as the
   median and the 95th percentile over the grid, and at the corners only, in arcsec.
   Compare with focus (mode 1) at the same DOF size.
2. **How large mode 8 actually gets.** Its amplitude in (a) the FAM 50/34 states (M2 dz
   median +474, Cam dz −431 µm, nMAD about 200 µm), (b) the 10/10 + pointing science-visit
   need, (c) the commanded Trim and the LUT itself, against elevation and rotator angle.
3. **What that costs.** The FWHM contribution at those amplitudes, against the AOS FWHM
   budget and the delivered image quality (value_added `psf_field` `pf_fwhm_p50`), in
   arcsec, with the quadrature fraction it adds stated as power.

## Question 2: is mode 8 real?

A real M2-against-camera piston at fixed focus shows up away from the corners, mostly as a
change of focus with field radius. Two tests on data we have:

1. **FAM full field.** Over the 301 FAM visits, Huber fit of the field-curvature DZ terms
   (DZ(k4, Z4) and the k4 terms of Z11) against the mode-8 amplitude of the 50/34 state.
   Because r(M2 dz, Cam dz) = −1.00 in those states, this asks whether the 34-mode fit
   measures mode 8 from the field or only carries it.
2. **Science-visit PSFs.** Huber fit of the radial FWHM field term (`psf_field`
   `pf_nb_fwhm_z4`) and the FWHM spread (`pf_fwhm_95_05`) against the mode-8 amplitude of
   the 10/10 + pointing recovery, per visit, with Pearson r and Spearman rho. If mode 8 is
   real at ±200 µm, visits with large amplitude should show a radial FWHM gradient; if not,
   no correlation beyond what step 1's prediction allows.

## Question 3: the LUT without mode 8

1. **Library:** `rubinwork.joint_state` takes an explicit list of kept modes (for example
   1–7 and 9–10) instead of only the first n. Tests: the old behaviour unchanged when the
   list is 1..n; a planted mode-8 signal is removed.
2. **Product:** new `visit_pairs_lut` variant `v23post-cells-10_10pt-az-no8` (10 DOF, modes
   1–7 and 9–10, pointing). M2 dz and Cam dz then move only at mode 1's ratio (Cam dz +1.00,
   M2 dz +0.68), so the LUT's split between them is no longer measured: I will report it
   against the current LUT's dz split rather than fit it. Local rebuild, as for the `-ccs`
   variants; no batch job.
3. **Comparison** with `10_10pt-az`, `-ccs-med`, `22_14pt-az` and v24: the dz trade, the cell
   floors and chi2/dof per hexapod axis, the M2 dx El 70 → 40 split, and the pointing
   residuals. Plus the same on 22/14 with its dz-pair mode dropped, if Question 1 shows the
   22-DOF analogue is as weak.

## Output

One PDF, `mode8.pdf`, with a text page before each group: Q1 FWHM against amplitude and the
observed amplitudes; Q2 the two fits; Q3 the LUT comparison. Log entries per step and
commits per step.

## Cost

Q1 and Q2 under an hour each on existing data. Q3: the library change with tests, one or two
local LUT rebuilds (about 30 min each, as before). No batch submission, no deletions.
