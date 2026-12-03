---
study: fast_moments
topic: optatmo
status: active
question: What is the fastest moment calculation accurate enough that the fitted v-modes and atmosphere do not change beyond their errors?
answer: ''
uses: {}
started: 2026-12-02
---

# `fast_moments`

## Question

What is the fastest moment calculation accurate enough that the fitted v-modes and atmosphere do not change beyond their errors?

## Current answer

None yet.

## Log

### 2026-12-03 — GPU timing: 260 times faster than 4 CPU cores

Slurm 48423591 (hopper, 1 GPU), same 742 bins of 2026031500200, run
`output/20261203_time_engine`. One value and gradient of chi2 in the production setting
(FFT, stamp 24 pix, oversampling 12) takes 0.022 s on the GPU against 5.74 s on 4 CPU
cores (median of 3 calls); compile 4.8 s. float32 and float64 take the same time on the
GPU, and moments agree to within 0.001 bin errors, so keep float64. Chunking only slows it
(0.04 to 0.19 s). MFT takes 0.005 to 0.009 s but keeps its errors (median 2.4 bin errors,
max 61). At 0.022 s an evaluation, a 300-iteration fit of 742 bins needs about 10 s of
GPU time against about an hour per visit in the CPU batch fits. Next: port the batch fit
to the GPU, which removes the need for a faster formula.

### 2026-12-03 — CPU timing of the Fraunhofer engine

`code/time_engine.py` in Slurm 48423396 (milano, 4 cores), run
`output/20261203_time_engine/`, all 742 bins of 2026031500200 at its fitted state. One
value-and-gradient of chi2 (s), and the largest moment change against production in bin
errors (dimensionless):

| setting | time (s) | max change / bin error |
|---|---|---|
| production: FFT, stamp 24, oversample 12, one vmap, float64 | 5.74 | 0 |
| same, float32 | 5.75 | 0.0003 |
| chunked lax.map, 128 / 32 / 8 bins per step | 7.8 / 7.9 / 7.2 | 1e-12 |
| oversample 11 | 4.97 | 0.28 |
| stamp 20 | 4.00 | 7.1 |
| MFT, 128 / 192 / 256 pupil samples | 1.35 / 2.03 / 3.10 | 237 / 63 / 61 |

On CPU none of the cheap knobs pays: float32 gives no speed, chunking is slower, and the
smaller grids cost accuracy. The MFT backend is 2 to 4 times faster, but its error does
not fall with pupil sampling (median 2.4 bin errors at 256 samples), which points to a
defect rather than undersampling; fixing it is the one CPU lever found. Production
takes 5.7 s here, against about 14 s per evaluation logged by the batch fits.

### 2026-12-02 — the Zernike-integral formula still fails at fit precision

`code/eval_formula.py`, run `output/20261202_eval_formula/` (`metrics.csv`,
`shifts.csv`, `eval_formula.pdf`). Three `optatmo_fits` `se50_34-ftf` visits: FAM
in-focus 2026031500200 and science 2025110500303, 2025110800286 (742 to 774 bins,
count). Truth is the fit's own Fraunhofer model at its final parameters (it reproduces
the stored model moments to 2.2e-16 arcsec**n). The formula is the `momfit_accuracy`
geometric phase-gradient moments with a sheared Gaussian atmosphere (sigma = FWHM /
2.3548), calibrated per moment by a Huber fit on the other two visits.

Median over the three visits, per fitted moment (all dimensionless):

| moment | Pearson r | Spearman rho | calibration slope | error / bin error | error / fit residual |
|---|---|---|---|---|---|
| e0 | 0.93 | 0.92 | 0.61 | 3.4 | 0.70 |
| e1 | 0.79 | 0.79 | 0.04 | 5.7 | 0.94 |
| e2 | 0.87 | 0.89 | 0.53 | 2.2 | 0.51 |
| M21 | 0.95 | 0.97 | 0.10 | 2.4 | 0.38 |
| M12 | 0.97 | 0.99 | 0.01 | 6.1 | 0.93 |
| M30 | 0.76 | 0.80 | 0.07 | 2.5 | 0.79 |
| M03 | 0.95 | 0.96 | 0.02 | 4.2 | 1.09 |
| M22 | 0.90 | 0.89 | 0.39 | 4.9 | 1.02 |

"Error" is the nmad of calibrated formula minus Fraunhofer; "fit residual" is the nmad of
data minus Fraunhofer model. The calibrated formula error is 2 to 6 bin errors and as
large as the fit's own residuals. The calibration slopes are not stable between visits:
e1 slope 0.48 on the FAM visit, 0.03 to 0.04 on the two science visits.

Linearized shift of the fitted parameters if the calibrated formula replaced the
Fraunhofer model, in parameter errors scaled by sqrt(chi2/dof) (chi2/dof 21, 47.5,
201 for the three visits): v1 -7.5, -11.3, -30.1; atmosphere FWHM +5.5, -32.4, -152.5;
largest over the 34 v-modes 10.7, 14.7, 106. The formula moves the fit by many errors on
every visit, so it cannot replace the Fraunhofer model, not even at 2nd order.

Speed: forward pass over about 770 bins on one loaded core, 4 s Fraunhofer (after
compilation) against 0.6 s formula (numpy, no gradient). The formula's gain is only
about 7x on the forward pass.

Engine smoke test (`code/time_engine.py`, 8 bins): the existing MFT backend is wrong as
configured (median moment change 3.8 bin errors at 128 pupil samples, hundreds at 96);
stamp 20 pix shifts moments by up to 1.5 bin errors; oversampling 11 is accurate (up to
0.08 bin errors) but not faster. Full-size CPU and GPU timing need batch jobs.

### 2026-12-02 — started

Study created. Prior work: `momfit_accuracy` (done) found the geometric phase-gradient
moments adequate only at 2nd order (e0 slope 0.52, R^2 0.93, dimensionless), with 3rd
and 4th-order moments dominated by diffraction; it judged accuracy against per-star noise
(S/N about 300), not by the effect on fitted parameters. Its code is in git at
`fc407bc` (`optatmo/code/moments_analytic.py`, `render_geometric.py`, `evaluate.py`,
`moments_fixedweight.py`, `psf_model.py`).

Plan, in order:

1. Re-evaluate the Zernike-integral (phase-gradient) formula against the JAX Fraunhofer
   model (`rubinwork.optatmo.jax_optatmo`) at the fitted wavefronts and per-cell errors of
   `optatmo_fits` `se50_34-ftf`; criterion: shift of fitted v1 and atmosphere FWHM
   against their errors. Includes 2nd order only and use as an initializer.
2. Exact weighted moments as an integral of the optical transfer function times the
   analytic Hermite-Gaussian transform of the HSM weight, with the atmosphere as a
   multiplicative transfer function; keeps diffraction, needs only low frequencies.
3. Speedups of the Fraunhofer model: matrix DFT onto detector pixels, lower
   oversampling, coarser bins, float32, JAX on GPU (S3DF A100, H200, L40S, B200
   partitions). Baseline: about 14 s per cost-and-gradient evaluation for 742 bins on
   4 CPU cores (famcwfs_prod rerun, Slurm 48352752).
